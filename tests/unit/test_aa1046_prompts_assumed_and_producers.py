"""The role prompts say where a producer adds something, what an assumed identifier a contract
depends on carries, and where the Developer confirms one before writing against it.

The Business Agent lists a producer only when its system cannot produce the outcome as it is or
is not the system the requirement changes; the Architect gives the fallback of an assumed
identifier its contract depends on and writes a stated guard on its own line; the Developer
confirms assumed identifiers in the estate's source and reads another repository from its
source. No file grew.
"""

from __future__ import annotations

from autonomous_agent.contracts import OutcomeProducer, Requirement, UserStory
from autonomous_agent.grounding.guidance import steering_text
from autonomous_agent.nodes.design_checks import CALLERS_LINE
from autonomous_agent.roles import factory
from autonomous_agent.roles.factory import load_prompt

#: The size of each file, in characters, before this change.
BUSINESS_PROMPT_CHARS = 10_546
DESIGN_PROMPT_CHARS = 19_246
DEVELOPER_PROMPT_CHARS = 11_999
STEERING_CHARS = {"business": 2_269, "architect_design": 2_048, "developer": 1_832}
#: The line of a description that states the guards of its entry points.
GUARDS_LINE = "Guards:"


def _flat(text: str) -> str:
    return " ".join(text.split())


def _business() -> str:
    return _flat(load_prompt("business"))


def _design() -> str:
    return _flat(load_prompt("architect_design"))


def _developer() -> str:
    return _flat(load_prompt("developer"))


def _child() -> str:
    """The role file as a story's Developer is handed it."""
    text = load_prompt("developer")
    for heading in factory.CHILD_DROPPED_SECTIONS:
        text = factory._without_section(text, heading)
    for _, old, new in factory.CHILD_BRIEF_EDITS:
        text = text.replace(old, new)
    return _flat(text)


def test_a_producer_is_listed_only_where_it_says_something() -> None:
    prompt = _business()
    assert "**A producer says what no criterion does.**" in prompt
    assert (
        "fill `producers` only when it is `not today` - its system cannot produce it as it is - "
        "or when that system is not the one the requirement changes" in prompt
    )
    assert "one entry per outcome the ask states" not in prompt
    assert "| `producers` | — | only where one says what no criterion does" in prompt
    assert {"outcome", "system", "today"} == set(OutcomeProducer.model_fields)
    assert "producers" in Requirement.model_fields
    steering = _flat(steering_text("business"))
    assert "names its producer only when it is `not today` or another system's" in steering


def test_a_criterion_is_never_restated_as_a_producer() -> None:
    assert "Never restate a criterion as a producer." in _business()


def test_an_outcome_todays_system_cannot_produce_stays_part_of_the_ask() -> None:
    assert (
        "An outcome today's system cannot produce is a requirement on that system: part of the "
        "ask, never an `Assumed:` criterion and never left to a design decision." in _business()
    )


def test_an_assumed_identifier_a_contract_depends_on_carries_a_fallback() -> None:
    prompt = _design()
    assert "list every other existing identifier the story relies on in `assumed`" in prompt
    assert "one line under `Open questions:`" in prompt
    assert (
        "When the contract depends on one - a helper it must call, a type it must return - the "
        "question states the fallback the design accepts if it does not exist." in prompt
    )
    assert "assumed" in UserStory.model_fields
    steering = _flat(steering_text("architect_design"))
    assert "a fallback when the contract depends on it" in steering


def test_a_stated_guard_is_written_on_its_guards_line() -> None:
    prompt = _design()
    assert (
        f"A guard a story states for an entry point - what stops a caller acting on another's "
        f"record - is a line of its description starting `{GUARDS_LINE}`" in prompt
    )
    assert "`<entry point>` - <guard>, parts separated by `;`" in prompt
    # The line is read as the callers' line is, and both are named where the caller is asked for.
    assert CALLERS_LINE == "Callers:" and f"`{CALLERS_LINE}`" in prompt
    assert "Every new route or entry point fills `caller`" in prompt


def test_the_developer_confirms_assumed_identifiers_before_writing_against_them() -> None:
    for prompt in (_developer(), _child()):
        assert (
            "When your story lists `assumed` identifiers, first confirm each one you will call "
            "in the estate's source" in prompt
        )
        assert (
            "report each that does not exist in `deviations` before you write code against it"
            in prompt
        )
    assert "confirmed in the estate's source" in _flat(steering_text("developer"))
    assert "confirmed in the estate's source" in _flat(factory.child_fallback_guidelines(None))


def test_another_repository_is_read_from_its_source() -> None:
    for prompt in (_developer(), _child()):
        assert (
            "Read a class of another repository of the estate from that repository's source "
            "(`scratch/<repo>`), never from a compiled artifact, which may be another build."
            in prompt
        )


def test_nothing_tells_a_role_to_reach_less() -> None:
    assert "never which services a design reaches" in _design()
    assert "Every service and file the trace reaches is in scope" in _design()
    assert "Every service and file the trace reaches is in scope" in _developer()
    assert "The feature not existing there yet is never a reason to exclude it" in _business()
    assert "List every actor, surface and channel the ask names" in _business()
    assert "**One requirement per outcome the ask names.**" in _business()


def test_no_file_grew() -> None:
    assert len(load_prompt("business")) <= BUSINESS_PROMPT_CHARS
    assert len(load_prompt("architect_design")) <= DESIGN_PROMPT_CHARS
    assert len(load_prompt("developer")) <= DEVELOPER_PROMPT_CHARS
    for role, before in STEERING_CHARS.items():
        assert len(steering_text(role)) <= before, role

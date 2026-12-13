"""The Business Agent's prompt and its steering file keep a requirement to what the ask says.

* an acceptance criterion restates one clause of the ask; one no clause supports is the
  requirement's single assumption, starts `Assumed:` and states no number the ask does not state;
* one requirement per outcome the ask names, none for a user interface the ask does not name;
* `logic` is the rule in at most 40 words, `input` and `measurable_output` a short phrase each;
* a scope term carries wording only when it is excluded or undecided, and every term stays recorded;
* at most three existing surfaces per requirement, the changed ones; more splits the requirement;
* the `RequirementSet` budgets follow, the schema keeps every field, and neither text grew.
"""

from __future__ import annotations

import pytest

from autonomous_agent.contracts import Requirement, RequirementSet, ScopeTerm
from autonomous_agent.grounding.guidance import steering_text
from autonomous_agent.roles.factory import fallback_guidelines, load_prompt
from autonomous_agent.verbosity import FIELD_BUDGETS

pytestmark = pytest.mark.unit

#: The sizes, in characters, of the two texts before they were rewritten.
PROMPT_CHARS_BEFORE = 10_578
STEERING_CHARS_BEFORE = 2_287


def _flat(text: str) -> str:
    return " ".join(text.split())


def _prompt() -> str:
    return _flat(load_prompt("business"))


def _steering() -> str:
    return _flat(steering_text("business"))


def test_a_criterion_restates_one_clause_of_the_ask() -> None:
    assert "A criterion restates one clause of the ask." in _prompt()
    assert (
        "| `acceptance_criteria` | 200 | one EARS sentence each, restating one clause of the ask |"
        in (_prompt())
    )
    assert "restating one clause of the ask" in _steering()


def test_an_unsupported_criterion_is_the_one_assumption_and_invents_no_number() -> None:
    for text in (_prompt(), _steering()):
        assert "no clause supports is an assumption" in text
        assert "at most one per requirement" in text
        assert "starts `Assumed:`" in text
        assert "never states a number the ask does not state" in text
    steering = _steering()
    assert "Always cover" not in steering
    assert "Concrete numbers" not in steering
    assert "criteria with numbers in them, the ask's own" in steering


def test_one_requirement_per_outcome_the_ask_names() -> None:
    assert "One requirement per outcome the ask names." in _prompt()
    assert "One requirement per outcome the ask names" in _steering()


def test_the_rule_is_forty_words_and_input_and_output_are_short_phrases() -> None:
    prompt = _prompt()
    assert "| `logic` | 280 | the rule, in at most 40 words" in prompt
    assert "| `input` | 100 | the data that arrives, named: a short phrase |" in prompt
    assert (
        "| `measurable_output` | 120 | what comes back: a short phrase a test can assert |"
        in prompt
    )
    assert "`input` and `measurable_output` do not restate the criteria" in prompt
    steering = _steering()
    assert "at most 40 words" in steering
    assert "a short phrase" in steering
    assert "does not restate the criteria" in steering


def test_a_scope_term_is_worded_only_when_excluded_or_undecided() -> None:
    prompt = _prompt()
    assert "only such a term carries a `reason`" in prompt
    assert "`assumption` keeps the wording of an `excluded` or `undecided` resolution" in prompt
    # Every term the ask names is still looked up and recorded: the in-scope ones are what the
    # design is checked against.
    assert "List every actor, surface and channel the ask names" in prompt
    assert "an `in_scope` term is its term, kind and evidence" in prompt
    assert "`scope_terms` is the structured record of what was looked up" in prompt


def test_at_most_three_changed_surfaces_and_a_larger_requirement_is_split() -> None:
    prompt = _prompt()
    assert "at most three, only the surfaces the requirement changes" in prompt
    assert "A requirement that changes more is split, never truncated." in prompt
    assert (
        "| `existing_surfaces` | 120 | one Lorekeeper component or route id each, at most three |"
        in (prompt)
    )
    steering = _steering()
    assert "at most three, only those the requirement changes" in steering
    assert "split" in steering and "never truncated" in steering
    for text in (prompt, steering):
        lowered = text.lower()
        assert "fewer surfaces" not in lowered and "fewer services" not in lowered


def test_no_user_interface_requirement_the_ask_does_not_name() -> None:
    sentence = (
        "No user-interface requirement unless the ask names a screen, a message text or a page."
    )
    assert sentence in _prompt()
    assert sentence in _steering()


def test_the_requirement_budgets_follow_the_prompt() -> None:
    budgets = FIELD_BUDGETS[RequirementSet.__name__]
    assert (budgets["input"], budgets["logic"], budgets["measurable_output"]) == (100, 280, 120)
    assert (budgets["statement"], budgets["acceptance_criteria"]) == (200, 200)
    assert (budgets["existing_surfaces"], budgets["assumption"]) == (120, 300)
    prompt = _prompt()
    for field, budget in budgets.items():
        assert f"| `{field}` | {budget:,} |" in prompt, field


def test_no_schema_field_is_removed() -> None:
    assert {
        "id",
        "statement",
        "input",
        "logic",
        "measurable_output",
        "acceptance_criteria",
        "existing_surfaces",
        "assumption",
    } <= set(Requirement.model_fields)
    assert {"term", "kind", "resolution", "evidence", "reason", "basis"} <= set(
        ScopeTerm.model_fields
    )
    assert "scope_terms" in Requirement.model_fields


def test_neither_text_grew() -> None:
    assert len(load_prompt("business")) <= PROMPT_CHARS_BEFORE
    assert len(steering_text("business")) <= STEERING_CHARS_BEFORE


def test_the_fallback_still_rewrites_the_steering_example() -> None:
    assert "for up to 1,000 reviews" in steering_text("business")
    fallback = fallback_guidelines("business", None)
    assert "for up to 1,000 items" in fallback and "1,000 reviews" not in fallback
    assert "starts `Assumed:`" in _flat(fallback)

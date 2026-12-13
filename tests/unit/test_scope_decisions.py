"""The Architect decides every assumed exclusion, and `design_gate` records what it said beside what the
design does.
"""

from __future__ import annotations

from typing import Any

from autonomous_agent.contracts import Design, RequirementSet, ScopeDecision
from autonomous_agent.nodes.scope import (
    ASSUMED_EXCLUSION_PHASE,
    assumed_exclusion_event,
    scope_record,
)
from autonomous_agent.nodes.segments import DesignSketch, assemble_design
from tests.unit.test_scope_basis import ASK, card, requirement_set, term


def stash(*terms: dict[str, Any]) -> dict[str, Any]:
    rs = RequirementSet.model_validate(requirement_set(*terms))
    return scope_record(rs, ASK).as_dict()


def design(*, writes: list[str], decisions: list[dict[str, Any]] | None = None) -> Design:
    from tests.unit.test_segments import design_sketch, story

    sketch = design_sketch("S1")
    built = story("S1").model_copy(update={"writes_under": writes})
    base = assemble_design(sketch, [[built]])
    return base.model_copy(
        update={"scope_decisions": [ScopeDecision.model_validate(d) for d in decisions or []]}
    )


def test_a_design_records_its_scope_decisions_and_old_designs_load() -> None:
    d = design(
        writes=["ts-rebook-service/src/"],
        decisions=[
            {"term": "email notification", "decision": "kept", "reason": "the ask asks for a reply"}
        ],
    )
    assert d.scope_decisions[0].decision == "kept"
    loaded = Design.model_validate(
        {k: v for k, v in d.model_dump().items() if k != "scope_decisions"}
    )
    assert loaded.scope_decisions == []


def test_the_sketch_carries_the_decisions_into_the_assembled_design() -> None:
    from tests.unit.test_segments import design_sketch, story

    sketch = design_sketch("S1").model_copy(
        update={
            "scope_decisions": [
                ScopeDecision(term="email notification", decision="reversed", reason="R8 needs it")
            ]
        }
    )
    assert assemble_design(sketch, [[story("S1")]]).scope_decisions[0].decision == "reversed"
    assert "scope_decisions" in DesignSketch.model_json_schema()["properties"]


def test_observed_reversed_when_a_story_reaches_the_surface() -> None:
    event = assumed_exclusion_event(
        stash(term()), design(writes=["ts-notification-service/src/main/java/"])
    )
    assert event is not None and event["phase"] == ASSUMED_EXCLUSION_PHASE
    [row] = event["decisions"]
    assert row["term"] == "email notification" and row["observed"] == "reversed"
    assert row["stated"] == "none"


def test_observed_kept_and_the_stated_decision_quoted() -> None:
    d = design(
        writes=["ts-rebook-service/src/"],
        decisions=[
            {"term": "Email Notification", "decision": "kept", "reason": "the reply is the message"}
        ],
    )
    [row] = assumed_exclusion_event(stash(term()), d)["decisions"]
    assert (row["stated"], row["observed"], row["reason"]) == (
        "kept",
        "kept",
        "the reply is the message",
    )


def test_no_assumed_exclusion_no_event() -> None:
    assert assumed_exclusion_event(stash(card()), design(writes=["ts-rebook-service/src/"])) is None
    assert assumed_exclusion_event(None, design(writes=["x/"])) is None


def test_the_architect_prompt_names_the_page_and_the_field() -> None:
    from autonomous_agent.roles.factory import load_prompt

    text = load_prompt("architect_design")
    assert "scope/assumed_exclusions.md" in text and "scope_decisions" in text

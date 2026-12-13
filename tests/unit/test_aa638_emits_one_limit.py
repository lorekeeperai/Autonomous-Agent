"""One length limit for `emits`, and routes exempt from it.

One constant (80) bounds both the identifier's length and the gate's oversize finding, and a
`METHOD /path` entry is an identifier at any length: the detail call does not refuse it and the gate
does not call it oversize.
"""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from autonomous_agent.authoring import DESCRIPTION_CAP_STATE, AuthoredStory, DescriptionCapState
from autonomous_agent.contracts import (
    EMITS_IDENTIFIER_MAX_CHARS,
    EMITS_MAX_CHARS,
    BlastRadius,
    Design,
    UserStory,
)
from autonomous_agent.grounding.consumers import (
    emits_findings,
    emitted_identifiers,
    is_identifier,
)
from tests.unit.test_design_gate import GUIDANCE

LONG_ROUTE = (
    "PUT /accounts/{accountId}/statements/{statementId}/lines/{lineId}/adjustments/{adjustmentId}"
)
STORY = {
    "id": "S-1",
    "requirement_ids": ["R1"],
    "title": "t",
    "description": "d",
    "test_plan": ["one"],
    "measurable_done": "done",
}


def test_the_identifier_limit_is_the_gates_oversize_limit() -> None:
    assert EMITS_IDENTIFIER_MAX_CHARS is EMITS_MAX_CHARS and EMITS_MAX_CHARS == 80
    # The bound is the oversize finding only - one rule decides what an identifier is
    # (`consumers.is_identifier`), and length is no part of it.
    assert is_identifier("x" * 80)
    assert is_identifier("x" * 81)
    assert "80 characters" in (UserStory.model_fields["emits"].description or "")


def test_a_route_is_an_identifier_at_any_length() -> None:
    assert len(LONG_ROUTE) > EMITS_MAX_CHARS
    assert is_identifier(LONG_ROUTE)
    # Only a method and one path: a sentence that starts with a method is still a sentence.
    assert not is_identifier("POST /orders and then some words that go on " + "x" * 60)


def test_the_detail_call_takes_a_sixty_one_character_identifier_and_a_long_route() -> None:
    token = DESCRIPTION_CAP_STATE.set(DescriptionCapState())
    try:
        story = AuthoredStory(**{**STORY, "emits": ["route:/" + "a" * 60, LONG_ROUTE]})
        assert len(story.emits) == 2
        # A long name is the gate's oversize finding, not a refusal; a sentence is refused at any
        # length.
        assert AuthoredStory(**{**STORY, "emits": ["x" * 81]}).emits == ["x" * 81]
        with pytest.raises(ValidationError, match="not an identifier"):
            AuthoredStory(**{**STORY, "emits": ["a sentence about " + "x" * 81]})
    finally:
        DESCRIPTION_CAP_STATE.reset(token)


def test_the_gate_does_not_call_a_long_route_oversize_and_looks_it_up() -> None:
    design = Design(
        markdown="# d",
        stories=[UserStory(**{**STORY, "emits": [LONG_ROUTE, "y" * 81]})],
        guidance=GUIDANCE,
        blast_radius=BlastRadius(summary="purely additive"),
    )
    assert emits_findings(design) == ["emits_oversize: S-1 has 1 identifier(s) over 80 chars"]
    assert emitted_identifiers(design)[0] == (LONG_ROUTE, "S-1")

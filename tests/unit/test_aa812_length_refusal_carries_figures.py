"""A length refusal can be met.

The refusal of an over-cap description states three figures in the cap's unit: the length sent,
the cap, and how much to cut.
"""

from __future__ import annotations

from typing import Any

import pytest
from pydantic import ValidationError

from autonomous_agent.authoring import (
    DESCRIPTION_CAP_STATE,
    DESCRIPTION_MAX_CHARS,
    DESCRIPTION_OVERAGE_ACCEPTED_CHARS,
    AuthoredStory,
    DescriptionCapState,
    over_cap_refusal,
)
from autonomous_agent.nodes.segments import StoryDetails
from tests.unit.test_segments import story

OVER = DESCRIPTION_OVERAGE_ACCEPTED_CHARS + 57


def _one(ident: str, **changes: Any) -> dict[str, Any]:
    return {**story(ident).model_dump(), **changes}


def _refusal(exc: ValidationError) -> str:
    (error,) = [e for e in exc.errors() if e["loc"][-1] == "description"]
    return str(error["msg"])


def test_the_refusal_text_carries_the_length_the_cap_and_the_overage() -> None:
    text = over_cap_refusal(DESCRIPTION_MAX_CHARS + OVER)
    assert f"{DESCRIPTION_MAX_CHARS + OVER:,} characters" in text, "the measured length"
    assert f"the cap is {DESCRIPTION_MAX_CHARS:,} characters" in text, "the cap, in its unit"
    assert f"{OVER} characters over" in text, "the overage"
    assert f"at least {OVER} characters" in text, "how much to cut"
    assert "words" in text, "and the same distance in the unit a model counts"


def test_outside_a_segment_the_refusal_carries_the_figures() -> None:
    with pytest.raises(ValidationError) as caught:
        AuthoredStory.model_validate(_one("S1", description="x" * (DESCRIPTION_MAX_CHARS + OVER)))
    assert over_cap_refusal(DESCRIPTION_MAX_CHARS + OVER) in _refusal(caught.value)


def test_inside_a_segment_the_refusal_names_the_story_field_and_carries_the_figures() -> None:
    state = DescriptionCapState(order=["S1", "S2"])
    token = DESCRIPTION_CAP_STATE.set(state)
    try:
        with pytest.raises(ValidationError) as caught:
            StoryDetails.model_validate(
                {
                    "stories": [
                        _one("S1"),
                        _one("S2", description="x" * (DESCRIPTION_MAX_CHARS + OVER)),
                    ]
                }
            )
    finally:
        DESCRIPTION_CAP_STATE.reset(token)
    (error,) = [e for e in caught.value.errors() if e["loc"][-1] == "description"]
    assert error["loc"] == ("stories", 1, "description")
    assert over_cap_refusal(DESCRIPTION_MAX_CHARS + OVER) in str(error["msg"])
    assert state.over_cap == [{"story": "S2", "chars": DESCRIPTION_MAX_CHARS + OVER, "over": OVER}]
    assert list(state.held) == ["S1"], "the other story is kept as sent, as before"


def test_a_text_within_the_cap_is_not_refused() -> None:
    loaded = AuthoredStory.model_validate(_one("S1", description="x" * DESCRIPTION_MAX_CHARS))
    assert len(loaded.description) == DESCRIPTION_MAX_CHARS

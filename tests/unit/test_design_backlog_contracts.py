"""Design backlog: the Architect prioritises, and a story carries it.

`UserStory` and `StorySkeleton` carry `priority` — one of the four levels, `P1` by default — and
`effort` — the Architect's `~Nm` / `~Nh` estimate, `None` by default. The sketch call is where the
Architect sees every story at once, so it is where the set is prioritised, and `assemble_design` copies
both fields from the skeleton onto the assembled story whatever the detail call said. `render_design`
shows them in the story section; the Architect prompt defines the four levels and asks
for the effort.

The defaults are what keeps every recorded `design.json` valid: none of them carries either field, and
the sweep here loads each one and reads `P1` / `None` off every story. This file tests that the
fields exist, travel and render.

No model call anywhere.
"""

from __future__ import annotations

import json
import re
from typing import Any

import pytest
from pydantic import ValidationError

from autonomous_agent.contracts import Design, UserStory
from autonomous_agent.nodes.render import render_design
from autonomous_agent.nodes.segments import DesignSketch, StorySkeleton, assemble_design
from autonomous_agent.roles.factory import load_prompt
from tests.harness.recorded_runs import measure, sweep, sweep_designs

# The two shared fixtures every gate test builds a design from, and the validation patch for artifacts
# recorded without `blast_radius` — imported, not copied, so the suites cannot drift on what a
# recorded artifact is (the `tests/unit/test_segments.py` discipline).
from tests.unit.test_dev_pool import _recorded_before_blast_radius
from tests.unit.test_task_gate import BLAST_RADIUS, GUIDANCE

pytestmark = pytest.mark.unit

#: The four levels, in order of priority.
LEVELS = ("P0", "P1", "P2", "P3")


def _story(ident: str = "S-1", **overrides: Any) -> UserStory:
    base: dict[str, Any] = {
        "id": ident,
        "requirement_ids": ["R1"],
        "title": f"story {ident}",
        "description": "Edit `A.java`.",
        "test_plan": ["unit"],
        "measurable_done": "the test passes",
    }
    return UserStory(**{**base, **overrides})


def _skeleton(ident: str = "S-1", **overrides: Any) -> StorySkeleton:
    base: dict[str, Any] = {
        "id": ident,
        "title": f"story {ident}",
        "requirement_ids": ["R1"],
        "intent": f"build {ident}",
    }
    return StorySkeleton(**{**base, **overrides})


def _design(*stories: UserStory) -> Design:
    return Design(
        markdown="## Overview\n\nOne service.\n",
        stories=list(stories),
        guidance=GUIDANCE,
        blast_radius=BLAST_RADIUS,
    )


# --- the two fields, their defaults and the four accepted values ---------------------------------


def test_a_story_carries_a_priority_and_an_effort_with_sdd_defaults() -> None:
    """A story and a skeleton both default to `P1` and to no effort; each of the four levels is
    accepted; a fifth is refused; `None` and `p1` for the priority read as the default — not because
    the schema invites them (an enum with a default is advertised as a plain
    `string`, unlike the nullable lists) but because refusing a spelling of "the default" would cost
    the whole `Design` again."""
    for default in (_story(), _skeleton()):
        assert default.priority == "P1", f"{type(default).__name__}: /sdd's default level is P1"
        assert default.effort is None, f"{type(default).__name__}: effort is unestimated by default"

    for level in LEVELS:
        assert _story(priority=level).priority == level
        assert _skeleton(priority=level).priority == level

    assert _story(effort="~30m").effort == "~30m"
    assert _skeleton(effort="~2h").effort == "~2h"

    for model in (_story, _skeleton):
        with pytest.raises(ValidationError, match="priority"):
            model(priority="P4")
        with pytest.raises(ValidationError, match="priority"):
            model(priority="high")

    assert _story(priority=None).priority == "P1", "null means 'not ranked', which is the default"
    assert _skeleton(priority=None).priority == "P1"
    assert _story(priority=" p2 ").priority == "P2", "a spelling of a level is not a fifth level"
    assert _skeleton(priority="p0").priority == "P0"


# --- the sketch is where the set is prioritised --------------------------------------------------


def test_the_sketch_priority_reaches_the_assembled_story() -> None:
    """`assemble_design` copies `priority` and `effort` from each skeleton onto its story — the sketch
    wins even when the detail call said something else, because the sketch call is the one that saw
    every story at once."""
    sketch = DesignSketch(
        markdown="## Overview\n\nOne service.\n",
        stories=[
            _skeleton("S-1", priority="P0", effort="~2h"),
            _skeleton("S-2", depends_on=["S-1"]),
            _skeleton("S-3", priority="P3", effort="~15m"),
        ],
        guidance=GUIDANCE,
        blast_radius=BLAST_RADIUS,
    )
    batches = [
        # S-1: the detail call left both fields at their defaults; S-2: it disagreed with the sketch.
        [_story("S-1"), _story("S-2", depends_on=["S-1"], priority="P3", effort="~5m")],
        [_story("S-3", priority="P3", effort="~15m")],
    ]
    design = assemble_design(sketch, batches)
    by_id = {story.id: story for story in design.stories}
    assert [story.id for story in design.stories] == ["S-1", "S-2", "S-3"], "sketch order kept"
    assert (by_id["S-1"].priority, by_id["S-1"].effort) == ("P0", "~2h")
    assert (by_id["S-2"].priority, by_id["S-2"].effort) == ("P1", None), "the sketch wins"
    assert (by_id["S-3"].priority, by_id["S-3"].effort) == ("P3", "~15m")
    # Nothing else of the story changed hands.
    assert by_id["S-2"].depends_on == ["S-1"]
    assert by_id["S-2"].model_dump(exclude={"priority", "effort"}) == _story(
        "S-2", depends_on=["S-1"]
    ).model_dump(exclude={"priority", "effort"})


# --- `render_design` shows them -------------------------------------------------------------------


def test_render_design_shows_priority_and_effort() -> None:
    """The story section carries one `**Priority:** … · **Effort:** …` line; an unestimated story
    reads `none` for its effort, the document's word for an absent value."""
    text = render_design(_design(_story("S-1", priority="P2", effort="~30m"), _story("S-2")))
    first = text[text.index("### S-1:") : text.index("### S-2:")]
    second = text[text.index("### S-2:") :]
    assert re.search(r"^\*\*Priority:\*\* P2 · \*\*Effort:\*\* ~30m$", first, re.MULTILINE), first
    assert re.search(r"^\*\*Priority:\*\* P1 · \*\*Effort:\*\* none$", second, re.MULTILINE), second
    # It sits with the story's other headline facts, before the description.
    assert (
        first.index("**Depends on:**") < first.index("**Priority:**") < first.index("Edit `A.java`")
    )


# --- the Architect is told what the levels mean ---------------------------------------------------


def test_the_architect_prompt_defines_the_four_levels() -> None:
    """The prompt names P0–P3 with their meaning — P0 a blocker nothing else starts before, P1
    fundamental, P2 important but not fundamental, P3 nice-to-have — and asks for an effort per story
    in `~Nm` / `~Nh`."""
    prompt = load_prompt("architect_design")
    meanings = {
        "P0": r"blocker",
        "P1": r"fundamental",
        "P2": r"important",
        "P3": r"nice-to-have",
    }
    for level, meaning in meanings.items():
        assert re.search(
            rf"\*\*{level}\*\*[^\n]*{meaning}", prompt
        ), f"{level} must be defined on one line with its /sdd meaning ({meaning!r})"
    assert re.search(
        r"P0[^\n]*nothing else[^\n]*until every P0", prompt, re.IGNORECASE
    ), "the P0 gate"
    assert re.search(r"`priority`", prompt), "the field is named as the model will fill it"
    assert re.search(r"`effort`[^\n]*`~Nm`[^\n]*`~Nh`", prompt), "effort in /sdd's two spellings"
    assert "P1" in prompt and "default" in prompt.lower(), "the default level is stated"


# --- every recorded design validates -------------------------------------------------------------


@sweep("designs")
def test_recorded_designs_still_validate() -> None:
    """Every recorded `design.json` on disk loads as a `Design`, and every story of it reads the two
    defaults — no recorded artifact carries either field, so the defaults are what keeps the corpus
    valid. The counts are measured, not asserted."""
    records = sweep_designs()
    designs = 0
    stories = 0
    recorded_with_priority = 0
    for record in records:
        assert record.error == "", f"{record.path}: {record.error}"
        data: dict[str, Any] = json.loads(record.path.read_text(encoding="utf-8"))
        try:
            design = Design.model_validate(_recorded_before_blast_radius(data))
        except ValidationError as exc:
            pytest.fail(f"{record.path} no longer parses as a Design: {exc}")
        designs += 1
        for raw, story in zip(data["stories"], design.stories, strict=True):
            stories += 1
            if "priority" in raw:
                recorded_with_priority += 1
                assert story.priority == raw["priority"], record.path
            else:
                assert story.priority == "P1", f"{record.path}: {story.id} defaults to P1"
            if "effort" in raw:
                assert story.effort == raw["effort"], record.path
            else:
                assert story.effort is None, f"{record.path}: {story.id} is unestimated"
    line = measure(
        "design_backlog_contracts.recorded_designs",
        designs=designs,
        stories=stories,
        stories_recorded_with_priority=recorded_with_priority,
    )
    assert designs, line

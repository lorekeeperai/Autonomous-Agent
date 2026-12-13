"""The sketch re-ask, the StoryDetails cap, the pool by write set.

* the Architect's sketch is measured by `shape.shape_report` right after its call; a finding re-asks the
  same conversation once with `shape.reask_prompt`, the second sketch is taken, an unparsable re-ask
  keeps the first; the Developer's plan sketch is never re-asked;
* the design's detail prompt states the 2,400-character cap; a second overflow in one segment is
  truncated at a sentence boundary and recorded `description_truncated`; outside a segment the cap
  refuses;
* `_run_pool` drops a declared batch dependency between disjoint write sets and records it.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError
from strands import Agent

from autonomous_agent.activity import RoleActivityRecorder
from autonomous_agent.authoring import DESCRIPTION_MAX_CHARS, AuthoredStory
from autonomous_agent.config import ShapeThresholds
from autonomous_agent.contracts import Design, TaskPlan
from autonomous_agent.ledger import read_trace
from autonomous_agent.nodes.design_gate import SHAPE_REASKED_KEY
from autonomous_agent.nodes.segments import (
    ARCHITECT_NODE,
    DESIGN_SEGMENTS,
    PLAN_SEGMENTS,
    SCHEDULE_NODE,
    TRACE_NODE,
    DesignSketch,
    PlanSketch,
    StorySkeleton,
    TaskDetails,
    author_in_segments,
    segment_prompt,
)
from autonomous_agent.roles.factory import _authoring_prompt
from autonomous_agent.shape import SHAPE_RULE, reask_prompt, shape_report
from tests.unit.test_segment_description_cap import ScriptedModel, _story_payload
from tests.unit.test_segments import (
    StubAgent,
    _story_details,
    design_sketch,
    plan_sketch,
    skeleton,
    task_skeleton,
)
from tests.unit.test_task_gate import BLAST_RADIUS, GUIDANCE, _ledger, task

pytestmark = pytest.mark.unit


def _sketch(*skeletons: StorySkeleton) -> DesignSketch:
    return DesignSketch(
        markdown="## Overview\n\nOne service.\n",
        stories=list(skeletons),
        guidance=GUIDANCE,
        blast_radius=BLAST_RADIUS,
    )


def _deep() -> DesignSketch:
    """A depth-4 chain with two P0 stories: two findings under the default thresholds."""
    return _sketch(
        skeleton("S1").model_copy(update={"priority": "P0"}),
        skeleton("S2", depends_on=("S1",)).model_copy(update={"priority": "P0"}),
        skeleton("S3", depends_on=("S2",)),
        skeleton("S4", depends_on=("S3",)),
    )


def _shallow() -> DesignSketch:
    return _sketch(
        skeleton("S1").model_copy(update={"priority": "P0"}),
        skeleton("S2", depends_on=("S1",)),
        skeleton("S3", depends_on=("S1",)),
        skeleton("S4", depends_on=("S1",)),
    )


def _shape_events(ledger: Any) -> list[dict[str, Any]]:
    return [
        e
        for e in read_trace(ledger)
        if e.get("node") == ARCHITECT_NODE and e.get("phase") == "shape"
    ]


async def test_a_failing_sketch_is_reasked_once_and_the_second_taken(tmp_path: Path) -> None:
    first = _deep()
    agent = StubAgent([first, _shallow(), _story_details("S1", "S2", "S3", "S4")])
    led, _ = _ledger(tmp_path)
    design = await author_in_segments(agent, DESIGN_SEGMENTS, "brief", size=4, ledger=led)
    assert isinstance(design, Design)
    assert [s.priority for s in design.stories] == ["P0", "P1", "P1", "P1"], "the second sketch"
    assert [c.output_model for c in agent.calls[:2]] == [DesignSketch, DesignSketch]
    report = shape_report(first.stories, ShapeThresholds())
    assert agent.calls[1].prompt == reask_prompt(report, ShapeThresholds())
    assert agent.calls[1].history, "the re-ask is made in the sketch's own conversation"
    assert len(agent.calls) == 3, "never a second re-ask"
    events = _shape_events(led)
    assert [e["round"] for e in events] == [1, 2]
    assert events[0]["depth"] == 4 and events[0]["p0_count"] == 2 and events[0]["findings"]
    assert events[1]["taken"] is True and events[1]["findings"] == [] and events[1]["depth"] == 2
    assert led[SHAPE_REASKED_KEY] is True


async def test_a_clean_sketch_is_not_reasked(tmp_path: Path) -> None:
    agent = StubAgent([_shallow(), _story_details("S1", "S2", "S3", "S4")])
    led, _ = _ledger(tmp_path)
    await author_in_segments(agent, DESIGN_SEGMENTS, "brief", size=4, ledger=led)
    assert len(agent.calls) == 2
    events = _shape_events(led)
    assert len(events) == 1 and events[0]["round"] == 1 and events[0]["findings"] == []
    assert {"depth", "p0_count", "p0_files", "findings"} <= set(events[0])
    assert SHAPE_REASKED_KEY not in led


@pytest.mark.parametrize("failure", ["raises", "unparsable"])
async def test_a_failed_reask_keeps_the_first_sketch(tmp_path: Path, failure: str) -> None:
    details = _story_details("S1", "S2", "S3", "S4")
    if failure == "raises":
        agent = StubAgent([_deep(), details], fails_on=2)
    else:
        agent = StubAgent([_deep(), "prose, not a sketch", details])
    led, _ = _ledger(tmp_path)
    design = await author_in_segments(agent, DESIGN_SEGMENTS, "brief", size=4, ledger=led)
    assert [s.priority for s in design.stories] == ["P0", "P0", "P1", "P1"], "the first sketch"
    assert len(agent.calls) == 3
    events = _shape_events(led)
    assert [e["round"] for e in events] == [1, 2]
    assert events[1]["taken"] is False and events[1]["error"]
    assert led[SHAPE_REASKED_KEY] is True


async def test_the_developer_plan_sketch_is_never_reasked(tmp_path: Path) -> None:
    chain = plan_sketch(
        task_skeleton("1", "S1"),
        *(
            task_skeleton(str(n), "S1").model_copy(update={"depends_on": [str(n - 1)]})
            for n in range(2, 7)
        ),
    )
    assert isinstance(chain, PlanSketch)
    agent = StubAgent([chain, TaskDetails(tasks=[task(str(n), steps=[]) for n in range(1, 7)])])
    led, _ = _ledger(tmp_path)
    plan = await author_in_segments(agent, PLAN_SEGMENTS, "the design", size=6, ledger=led)
    assert isinstance(plan, TaskPlan)
    assert len(agent.calls) == 2
    assert not [e for e in read_trace(led) if e.get("phase") == "shape"]
    assert SHAPE_REASKED_KEY not in led


def test_detail_prompt_states_the_cap() -> None:
    sentence = (
        f"Each story description is at most {DESCRIPTION_MAX_CHARS:,} characters (aim for 1,200)."
    )
    design = design_sketch("S1")
    assert sentence in segment_prompt(design, design.stories, [], number=1, of=1)
    plan = plan_sketch(task_skeleton("1", "S1"))
    assert sentence not in segment_prompt(plan, plan.tasks, [], number=1, of=1)


async def test_second_overflow_in_a_segment_is_truncated_at_a_sentence(tmp_path: Path) -> None:
    sentence = "The service exports `price(quote)` and raises on a duplicate. "
    # Far enough over that the first answer is refused, not cut.
    over_cap = sentence * (DESCRIPTION_MAX_CHARS // len(sentence) + 8)
    model = ScriptedModel(
        [
            ("DesignSketch", design_sketch("S1").model_dump()),
            ("StoryDetails", _story_payload("S1", over_cap)),
            # Asked again alone; refused once there, then cut.
            ("DescriptionRewrite", {"description": over_cap}),
            ("DescriptionRewrite", {"description": over_cap}),
        ]
    )
    led, _ = _ledger(tmp_path)
    agent = Agent(
        name=ARCHITECT_NODE,
        model=model,
        system_prompt="stand-in architect prompt",
        tools=[],
        hooks=[RoleActivityRecorder(ARCHITECT_NODE, led)],
        callback_handler=None,
    )
    design = await author_in_segments(agent, DESIGN_SEGMENTS, "brief", size=1, ledger=led)
    described = design.stories[0].description
    assert len(described) <= DESCRIPTION_MAX_CHARS and described.endswith("duplicate.")
    assert over_cap.startswith(described), "cut, nothing appended"
    assert len(model.calls) == 4, "asked again alone, refused once there, then truncated"
    truncated = [e for e in read_trace(led) if e.get("phase") == "description_truncated"]
    assert len(truncated) == 1
    assert truncated[0]["node"] == TRACE_NODE and truncated[0]["role"] == ARCHITECT_NODE
    assert truncated[0]["segment"] == 1
    # The rewrite is measured stripped of its trailing space.
    assert truncated[0]["stories"] == [
        {"story": "S1", "from": len(over_cap.strip()), "to": len(described)}
    ]


def test_outside_a_segment_the_cap_still_refuses() -> None:
    payload = _story_payload("S1", "x. " * DESCRIPTION_MAX_CHARS)["stories"][0]
    for _ in range(3):
        with pytest.raises(ValidationError, match="the cap is 2,400 characters"):
            AuthoredStory.model_validate(payload)


async def test_pool_ignores_dependencies_between_disjoint_write_sets(tmp_path: Path) -> None:
    def writes(story: StorySkeleton, *paths: str) -> StorySkeleton:
        return story.model_copy(update={"writes_under": list(paths)})

    sketch = _sketch(
        writes(skeleton("S1"), "svc-a/src/"),
        writes(skeleton("S2", depends_on=("S1",)), "svc-b/src/"),
        writes(skeleton("S3", depends_on=("S1",)), "svc-a/src/Price.java"),
        skeleton("S4", depends_on=("S1",)),
    )
    agent = StubAgent([sketch, *(_story_details(f"S{n}") for n in range(1, 5))])
    led, _ = _ledger(tmp_path)
    design = await author_in_segments(agent, DESIGN_SEGMENTS, "brief", size=1, ledger=led, width=4)
    assert [s.id for s in design.stories] == ["S1", "S2", "S3", "S4"]
    opening = next(e for e in read_trace(led) if e.get("node") == SCHEDULE_NODE)
    assert opening["declared_dependencies"] == {"1": [], "2": [1], "3": [1], "4": [1]}
    assert opening["dependencies"] == {"1": [], "2": [], "3": [1], "4": [1]}
    assert opening["dependencies_ignored"] == {"2": [1]}
    assert opening["waves"] == [[1, 2], [3, 4]]


def test_architect_prompt_carries_the_shape_rule() -> None:
    # The rendered prompt: the file carries `{{shape_*}}` placeholders.
    prompt = " ".join(_authoring_prompt("architect_design").split())
    assert SHAPE_RULE in prompt
    limits = ShapeThresholds()
    for phrase in (
        f"at most {limits.max_depth} stories deep",
        f"at most {limits.max_p0} P0",
        f"at most {limits.p0_max_files} paths",
        f"at most {limits.p0_max_tasks} tasks",
    ):
        assert phrase in prompt, phrase

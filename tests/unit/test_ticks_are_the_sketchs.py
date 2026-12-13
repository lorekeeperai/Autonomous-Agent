"""Ticks are the sketch's.

On a segmented implementing Developer run the code is written in the sketch loop, and the detail calls
are fresh conversations that never see the implementation, so a batch's answer is no authority on what
was done. `TaskSkeleton.done` is authored in the sketch call, `assemble_plan` copies it and records a
disagreeing detail as a `ticks` finding, `PlanSketch` refuses a tick without an implementation, and the
plan batch is told to copy the tick.
"""

from __future__ import annotations

from pathlib import Path

import pytest
from pydantic import ValidationError

from autonomous_agent.contracts import Task, TaskPlan
from autonomous_agent.ledger import read_trace
from autonomous_agent.nodes.segments import (
    COPY_TICK_SENTENCE,
    DESIGN_SEGMENTS,
    PLAN_SEGMENTS,
    SEGMENT_RECONCILED,
    TRACE_NODE,
    AccountRepair,
    PlanSketch,
    TaskDetails,
    TaskSkeleton,
    assemble_plan,
    author_in_segments,
    segment_prompt,
)
from tests.unit.test_segment_unfinished_reconciled import IMPL
from tests.unit.test_segments import (
    StubAgent,
    _plan_sketch_of,
    design_sketch,
    plan_sketch,
    skeleton,
    task_skeleton,
)
from tests.unit.test_task_gate import _ledger, task

pytestmark = pytest.mark.unit


def _ticked(ident: str, *stories: str, done: bool = True) -> TaskSkeleton:
    return task_skeleton(ident, *stories).model_copy(update={"done": done})


def _implementing(*skeletons: TaskSkeleton) -> PlanSketch:
    """An implementing sketch with these skeletons, ticks included: the base sketch is built unticked (a
    ticked skeleton without an implementation is exactly what the validator refuses) and the ticked ones
    put in beside the implementation."""
    base = plan_sketch(*(sk.model_copy(update={"done": False}) for sk in skeletons))
    return base.model_copy(update={"implementation": IMPL, "tasks": list(skeletons)})


def _s3_shape() -> tuple[PlanSketch, list[list[Task]]]:
    """Ten tasks on one story in four batches; the detail calls of batches 1 and 3
    answered `done: false` for work that was in the worktree."""
    ids = [str(n) for n in range(1, 11)]
    sketch = _implementing(*(_ticked(i, "S-3") for i in ids))
    batches = [["1", "2", "3"], ["4", "5", "6"], ["7", "8", "9"], ["10"]]
    answered = [
        [task(i, stories=["S-3"], done=(n not in (1, 3))) for i in group]
        for n, group in enumerate(batches, start=1)
    ]
    return sketch, answered


def test_a_detail_batch_cannot_untick_what_the_sketch_ticked() -> None:
    """The S-3 shape assembles 10/10, with one `ticks` finding per batch that disagreed and no
    assembly-supplied `unfinished` entry - the work was done and the sketch said so."""
    sketch, answered = _s3_shape()
    findings: list[AccountRepair] = []
    plan = assemble_plan(sketch, answered, findings=findings)
    assert all(t.done for t in plan.tasks), [t.id for t in plan.tasks if not t.done]
    assert plan.unfinished == []
    assert [(f.kind, f.story) for f in findings] == [("ticks", "batch 1"), ("ticks", "batch 3")]
    assert findings[0].restored == ("1", "2", "3") and findings[0].tasks == ("1", "2", "3")
    assert findings[1].restored == ("7", "8", "9")
    assert "'1', '2', '3'" in findings[0].text and "batch 1" in findings[0].text


def test_a_detail_batch_cannot_tick_what_the_sketch_left_unticked() -> None:
    """The other direction: a detail that ticks a task the sketch left open is overruled too, and the
    story then owes the `unfinished` entry the ticks support."""
    sketch = _implementing(_ticked("t1", "S-1"), _ticked("t2", "S-2", done=False))
    findings: list[AccountRepair] = []
    plan = assemble_plan(
        sketch,
        [[task("t1", stories=["S-1"], done=True)], [task("t2", stories=["S-2"], done=True)]],
        findings=findings,
    )
    assert [t.done for t in plan.tasks] == [True, False]
    ticks = [f for f in findings if f.kind == "ticks"]
    assert [(f.story, f.tasks, f.restored) for f in ticks] == [("batch 2", ("t2",), ())]
    assert [f.story for f in findings if f.kind == "supplied"] == ["S-2"]


def test_a_detail_that_agrees_leaves_no_finding() -> None:
    sketch = _implementing(_ticked("t1", "S-1"), _ticked("t2", "S-1"))
    findings: list[AccountRepair] = []
    plan = assemble_plan(
        sketch,
        [[task("t1", stories=["S-1"], done=True), task("t2", stories=["S-1"], done=True)]],
        findings=findings,
    )
    assert all(t.done for t in plan.tasks) and findings == []


def test_a_plan_only_sketch_may_not_tick() -> None:
    """The `TaskPlan._coherent` rule, one sketch call early: it costs a re-ask of the sketch, not of
    every detail batch."""
    with pytest.raises(ValidationError, match="no implementation was attached"):
        plan_sketch(_ticked("t1", "S-1"))
    plan_sketch(_ticked("t1", "S-1", done=False))  # unticked is the plan-only shape


def test_the_plan_batch_is_told_to_copy_the_tick() -> None:
    sketch = _implementing(_ticked("t1", "S-1"), _ticked("t2", "S-1", done=False))
    prompt = segment_prompt(sketch, sketch.tasks, [], number=1, of=1)
    assert COPY_TICK_SENTENCE in prompt
    # Verbatim: a task has no steps to write, so the sentence names its fields.
    assert COPY_TICK_SENTENCE == (
        "Each task's `done` is already recorded in the sketch above and the assembly copies it from "
        "there: write it exactly as sketched. A detail call writes the task's fields, never verdicts."
    )
    assert '"done": true' in prompt and '"done": false' in prompt
    design = design_sketch("S1")
    assert COPY_TICK_SENTENCE not in segment_prompt(design, [skeleton("S1")], [], number=1, of=1)


async def test_the_reconciled_event_carries_the_tick_repairs(tmp_path: Path) -> None:
    """Driven through the engine: the one `reconciled` event names what the sketch restored."""
    sketch = _implementing(_ticked("1", "S-1"), _ticked("2", "S-2"))
    agent = StubAgent(
        [
            sketch,
            TaskDetails(tasks=[task("1", stories=["S-1"], done=False, steps=[])]),
            TaskDetails(tasks=[task("2", stories=["S-2"], done=True, steps=[])]),
        ]
    )
    led, _ = _ledger(tmp_path)
    plan = await author_in_segments(agent, PLAN_SEGMENTS, "the design", size=1, ledger=led)
    assert isinstance(plan, TaskPlan) and all(t.done for t in plan.tasks)
    events = [
        e
        for e in read_trace(led)
        if e.get("node") == TRACE_NODE and e.get("phase") == SEGMENT_RECONCILED
    ]
    assert len(events) == 1
    assert events[0]["ticks_from_sketch"] == ["1"] and events[0]["detail_disagreed"] == ["1"]
    assert events[0]["supplied"] == [] and events[0]["dropped"] == []


def test_exit_criteria_ticks_are_the_sketchs() -> None:
    """The ticks are the sketch's end to end: the field, both directions, the refusal, the prompt, the round-trip."""
    # 1. the field and its description
    field = TaskSkeleton.model_fields["done"]
    assert task_skeleton("t", "S-1").done is False
    assert "workspace" in str(field.description) and "plan-only" in str(field.description)
    # 2. the S-3 shape
    sketch, answered = _s3_shape()
    findings: list[AccountRepair] = []
    plan = assemble_plan(sketch, answered, findings=findings)
    assert sum(t.done for t in plan.tasks) == 10 and plan.unfinished == []
    assert [(f.kind, f.story) for f in findings] == [("ticks", "batch 1"), ("ticks", "batch 3")]
    # 3. the other direction: a detail's `done: true` over a skeleton the sketch left unticked (in a
    #    sketch that ticked another task, so the sketch authored its ticks)
    findings = []
    plan2 = assemble_plan(
        _implementing(_ticked("t0", "S-1"), _ticked("t1", "S-1", done=False)),
        [[task("t0", stories=["S-1"], done=True), task("t1", stories=["S-1"], done=True)]],
        findings=findings,
    )
    assert [t.done for t in plan2.tasks] == [True, False]
    assert any(f.kind == "ticks" and f.tasks == ("t1",) for f in findings)
    # 3b. a sketch that ticked nothing hands the verdict to the details
    findings = []
    legacy = assemble_plan(
        _implementing(_ticked("t1", "S-1", done=False)),
        [[task("t1", stories=["S-1"], done=True)]],
        findings=findings,
    )
    assert legacy.tasks[0].done is True and findings == []
    # 4. plan-only refusal
    with pytest.raises(ValidationError):
        plan_sketch(_ticked("t1", "S-1"))
    # 5. the prompt
    ticked = _implementing(_ticked("t1", "S-1"))
    assert COPY_TICK_SENTENCE in segment_prompt(ticked, ticked.tasks, [], number=1, of=1)
    assert '"done": true' in segment_prompt(ticked, ticked.tasks, [], number=1, of=1)
    assert COPY_TICK_SENTENCE not in segment_prompt(
        design_sketch("S1"), [skeleton("S1")], [], number=1, of=1
    )
    # 6. an implementing plan round-trips through the sketch helper byte-equal
    whole = plan
    again = assemble_plan(_plan_sketch_of(whole), [[t] for t in whole.tasks])
    assert again.model_dump_json() == whole.model_dump_json()
    assert DESIGN_SEGMENTS.artifact == "design"  # the design side is untouched by construction

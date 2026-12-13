"""Slice blast radius: a manufactured per-story slice carries only the impacts its
own tasks repair.

`tests/unit/test_dev_pool.py::_slices_of` partitions a recorded whole-run plan into the per-story plans a
dispatcher's children would have written, so the merge can be measured against real artifacts. `TaskPlan`'s
repaired-by validator holds a child to citing only its *own* tasks, so a slice handed the whole plan's
`blast_radius` would be refused.
"""

from __future__ import annotations

from autonomous_agent.contracts import BlastRadius, Impact, TaskPlan
from autonomous_agent.nodes.dev_pool import merge_task_plans
from tests.unit import test_dev_pool
from tests.unit.test_dev_pool import _slices_of
from tests.unit.test_task_gate import GUIDANCE, task

CHANGED = "ts-order-service@master::order.service.OrderServiceImpl.getOrderById#1:3f2a1c"
DEPENDENT = "ts-preserve-service@master::preserve.service.PreserveServiceImpl.preserve#2:86ae48"
IMPACT = Impact(
    component=DEPENDENT,
    service="ts-preserve-service",
    files=["ts-preserve-service/src/main/java/preserve/service/PreserveServiceImpl.java"],
    effect="reads `orderStatus` off the response, which the change drops.",
    repaired_by="2.1",
)
RADIUS = BlastRadius(
    changed=[CHANGED],
    traced=[CHANGED],
    impacts=[IMPACT],
    summary="one change to the order lookup; its one dependent is repaired by task 2.1 of S-2",
)


def _whole() -> TaskPlan:
    """Two stories; the one impact is repaired by a task of the *second* story, so a slice of the first
    that carried the whole radius would cite a task it does not have."""
    return TaskPlan(
        markdown="# Plan\n\n## Tasks\n\n- [ ] 1.1\n- [ ] 2.1\n",
        tasks=[task("1.1", stories=["S-1"]), task("2.1", stories=["S-2"], depends_on=["1.1"])],
        guidance=GUIDANCE,
        blast_radius=RADIUS,
    )


def test_a_slice_carries_only_the_impacts_its_tasks_repair() -> None:
    order, slices = _slices_of(_whole())
    assert order == ["S-1", "S-2"]
    assert slices["S-1"].blast_radius.impacts == []
    assert slices["S-2"].blast_radius.impacts == [IMPACT]
    for story in order:
        assert slices[story].blast_radius.changed == [CHANGED], story
        assert slices[story].blast_radius.traced == [CHANGED], story
        assert slices[story].blast_radius.summary == RADIUS.summary, story


def test_the_merge_round_trips_every_impact() -> None:
    whole = _whole()
    order, slices = _slices_of(whole)
    result = merge_task_plans(slices, order)
    merged = result.plan.blast_radius
    assert len(merged.impacts) == len(whole.blast_radius.impacts) == 1
    assert merged.impacts[0].repaired_by == result.id_map["S-2"]["2.1"]
    assert merged.impacts[0].component == DEPENDENT
    assert merged.changed == whole.blast_radius.changed
    assert merged.traced == whole.blast_radius.traced


def test_exit_criteria_slice_blast_radius() -> None:
    """A slice carries only the impacts its own tasks repair. The four
    plan sweeps of `test_dev_pool.py` are the corpus half and run in the same suite."""
    slice_radius = test_dev_pool._slice_radius
    assert slice_radius(RADIUS, [task("1.1", stories=["S-1"])]).impacts == []
    assert slice_radius(RADIUS, [task("2.1", stories=["S-2"])]).impacts == [IMPACT]
    whole = _whole()
    order, slices = _slices_of(whole)
    assert [slices[s].blast_radius.impacts for s in order] == [[], [IMPACT]]
    assert all(slices[s].blast_radius.changed == whole.blast_radius.changed for s in order)
    assert all(slices[s].blast_radius.traced == whole.blast_radius.traced for s in order)
    result = merge_task_plans(slices, order)
    merged = result.plan.blast_radius
    assert len(merged.impacts) == 1
    assert merged.impacts[0].repaired_by == result.id_map["S-2"]["2.1"]
    assert (merged.changed, merged.traced) == (
        whole.blast_radius.changed,
        whole.blast_radius.traced,
    )
